# RQ5 · 纯采集干预的封存配对结果

阶段 R 封存池回溯。每任务先平均五个配对种子，再在每套 ADS 内平均场景，最后对 ADS 等权。区间采用 10,000 次整块配对自助抽样的 2.5% 和 97.5% 分位数，随机种子 202。双侧精确 p 穷举全部 ADS 块符号翻转，含零块和并列。Holm 按队列和指标分别校正本表可配对对照，与原论文更大的检验族分列。胜平负以任务为单位，容差 1e−12，NLL、Brier 和开销越低越好。差值均取左臂减右臂。无碰撞任务保留命中数，召回未定义，未知区域无碰撞时跳过该项。同谱系依赖可能影响推断。命中数指压力分布下的碰撞用例。

## 预测分母和证据范围

平台 B 及自然驾驶池各有 1,200 例。第 21 次选例前的剩余池含 1,180 例。固定预测在第 20、50、100 次付费后均排除共同序列前 100 例，预登记与实际有效留出均为 1,100 例。第 20 次之后尚未查看的 80 个后续前缀样本未计入固定留出。平台 A 的相应分母是 1,980 和 1,800。无“剩余池”标记的预测行均使用固定留出。

合并宽域与自然驾驶队列均有三项纯采集对照。错配及其多源、单源分层仅封存完整潜方差对照。概率 UCB、潜均值贪心的错配轨迹缺失，对应比较不可估计。未以正常历史替代，未启动新选例。

自然全量保留 6 项无碰撞任务。正例层共 42 项，其中碰撞数小于 180 的任务构成稀疏层。下表列出封存多步预测中本文方法的固定留出结果。三种纯采集臂只在共同前缀后改变选例。

|付费数|每条轨迹有效分母|NLL|Brier|
|---|---|---|---|
|20|1,100|0.271576265|0.080338176|
|50|1,100|0.237920983|0.069254962|
|100|1,100|0.217861811|0.062141636|

### 统计行与可核验账本

|队列及方法|封存行|已核验账本|
|---|---|---|
|full/Ours|370|370|
|full/full_var_lq|370|1|
|full/prob_ucb|370|1|
|full/latent_greedy|370|1|
|mismatch/Ours|370|31|
|mismatch/full_var_lq|370|31|
|自然全量四臂|960|960|

统计采用完整封存表。账本列仅统计可重核的顺序与反馈摘要，其中 SAC 跟驰制动场景种子 11 的 5 份示例账本与封存表摘要不同，账本自身哈希、共同前缀、命中数和 AURC 已独立核对，两种摘要均保留，原始逐笔一致性无法据此确认。压缩 JSON 保存每项指标的全部受损任务、逐任务与逐块差值、有效分母和封存文件摘要。新增物理执行 0。

## 正常宽域 · 74 项任务 / 20 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|74/20|0.43482329|0.43397368|+0.00084961|[-0.00023361, +0.00254366]|0.3154640198|0.6309280396|29/21/24|PPO-MD/ramp_arrival_strata -0.007386|
|Ours − full_var_lq|R(100)|74/20|0.45969820|0.45818255|+0.00151565|[+0.00001497, +0.00340503]|0.09223175049|0.184463501|13/48/13|CBF-QP/ramp_arrival_strata -0.009877|
|Ours − full_var_lq|R_UU(100)|74/20|0.45716740|0.45664095|+0.00052645|[-0.00162878, +0.00319112]|0.6730175018|0.6730175018|20/20/34|CBF-QP/ramp_arrival_strata -0.020408|
|Ours − full_var_lq|Cluster@100|74/20|0.73412478|0.72550423|+0.00862054|[+0.00320755, +0.01373464]|0.006774902344|0.01354980469|17/50/7|CBF-QP/two_vehicle_t_junction_merge -0.085714|
|Ours − full_var_lq|NLL@20|74/20|0.20041865|0.20041865|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − full_var_lq|Brier@20|74/20|0.05737973|0.05737973|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|AURC|74/20|0.43482329|0.43425489|+0.00056840|[-0.00132472, +0.00285959]|0.6203155518|0.6309280396|32/16/26|Linear-MPC/cut_out_rear_gap -0.019138|
|Ours − prob_ucb|R(100)|74/20|0.45969820|0.45954808|+0.00015012|[-0.00202991, +0.00253049]|0.9061126709|0.9061126709|18/39/17|CCPPO/two_vehicle_unprotected_left_turn -0.033333|
|Ours − prob_ucb|R_UU(100)|74/20|0.45716740|0.46001131|-0.00284391|[-0.00531587, -0.00021063]|0.0435256958|0.0870513916|25/10/39|CCPPO/two_vehicle_unprotected_left_turn -0.051613|
|Ours − prob_ucb|Cluster@100|74/20|0.73412478|0.74858038|-0.01445560|[-0.02353173, -0.00524063]|0.008390426636|0.01354980469|13/36/25|Beam-Search/car_following_braking_onset -0.120000|
|Ours − prob_ucb|NLL@20|74/20|0.20041865|0.20041865|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|Brier@20|74/20|0.05737973|0.05737973|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − latent_greedy|AURC|74/20|0.43482329|0.43251199|+0.00231130|[+0.00055739, +0.00425571]|0.02448272705|0.07344818115|31/19/24|COptiDICE/two_vehicle_t_junction_merge -0.014442|
|Ours − latent_greedy|R(100)|74/20|0.45969820|0.45567491|+0.00402329|[+0.00134403, +0.00697529]|0.0114440918|0.03433227539|21/39/14|COptiDICE/two_vehicle_t_junction_merge -0.027338|
|Ours − latent_greedy|R_UU(100)|74/20|0.45716740|0.45174137|+0.00542603|[+0.00203828, +0.00945055]|0.003833770752|0.01150131226|44/11/19|CBF-QP/ramp_arrival_strata -0.028571|
|Ours − latent_greedy|Cluster@100|74/20|0.73412478|0.71654880|+0.01757597|[+0.01070989, +0.02464578]|0.000114440918|0.0003433227539|30/37/7|CBF-QP/two_vehicle_t_junction_merge -0.085714|
|Ours − latent_greedy|NLL@20|74/20|0.20041865|0.20041865|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − latent_greedy|Brier@20|74/20|0.05737973|0.05737973|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|

### AURC 受损任务

- Ours − full_var_lq　CBF-QP/ramp_arrival_strata（-0.003920）、CBF-QP/two_vehicle_t_junction_merge（-0.000262）、CBF-QP/two_vehicle_unsignalized_intersection（-0.000526）、CCPPO/two_vehicle_unprotected_left_turn（-0.000238）、CCPPO/two_vehicle_unsignalized_intersection（-0.002200）、CL-PPO/two_vehicle_unprotected_left_turn（-0.002418）、Decision-Transformer/cut_in_onset（-0.000302）、Decision-Transformer/side_encroachment（-0.000010）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.000103）、Frenet-Lattice/two_vehicle_unprotected_left_turn（-0.000208）、IDM-MD/two_vehicle_unsignalized_intersection（-0.000287）、PPO-MD/ramp_arrival_strata（-0.007386）、PPO-MD/two_vehicle_t_junction_merge（-0.002989）、MC-PPO/cut_in_onset（-0.000395）、Social-DDQN/cut_in_onset（-0.000458）、Social-DDQN/cut_out_rear_gap（-0.000093）、Social-DDQN/side_encroachment（-0.000008）、Beam-Search/cut_in_onset（-0.001309）、IDM-MOBIL/cut_out_rear_gap（-0.002688）、Linear-MPC/cut_out_rear_gap（-0.000443）、Nonlinear-MPC/cut_in_onset（-0.000010）、Nonlinear-MPC/cut_out_rear_gap（-0.002784）、PPO/cut_in_onset（-0.000275）、PPO/cut_out_rear_gap（-0.000064）
- Ours − prob_ucb　CBF-QP/two_vehicle_unprotected_left_turn（-0.006445）、CCPPO/two_vehicle_t_junction_merge（-0.000250）、CCPPO/two_vehicle_unprotected_left_turn（-0.012321）、CCPPO/two_vehicle_unsignalized_intersection（-0.009075）、CL-PPO/two_vehicle_unprotected_left_turn（-0.000842）、CL-PPO/two_vehicle_unsignalized_intersection（-0.007148）、SAC/cut_in_onset（-0.000140）、COptiDICE/ramp_arrival_strata（-0.000713）、COptiDICE/two_vehicle_t_junction_merge（-0.012140）、COptiDICE/two_vehicle_unsignalized_intersection（-0.000030）、Decision-Transformer/car_following_braking_onset（-0.000056）、Macro-DQN/ramp_arrival_strata（-0.007609）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.000838）、PPO-MD/ramp_arrival_strata（-0.013773）、PPO-MD/two_vehicle_unsignalized_intersection（-0.000253）、MC-PPO/cut_out_rear_gap（-0.000432）、Social-DDQN/cut_in_onset（-0.003189）、Beam-Search/cut_in_onset（-0.004925）、FVDM-Lane/cut_out_rear_gap（-0.000915）、IDM-MOBIL/cut_out_rear_gap（-0.010394）、Linear-MPC/cut_in_onset（-0.000679）、Linear-MPC/cut_out_rear_gap（-0.019138）、Nonlinear-MPC/car_following_braking_onset（-0.000106）、Nonlinear-MPC/cut_in_onset（-0.000733）、Nonlinear-MPC/cut_out_rear_gap（-0.007809）、UCT/car_following_braking_onset（-0.000089）
- Ours − latent_greedy　CBF-QP/ramp_arrival_strata（-0.000216）、CBF-QP/two_vehicle_unprotected_left_turn（-0.000449）、CL-PPO/two_vehicle_unprotected_left_turn（-0.003234）、SAC/car_following_braking_onset（-0.000012）、SAC/cut_in_onset（-0.000291）、COptiDICE/two_vehicle_t_junction_merge（-0.014442）、Decision-Transformer/car_following_braking_onset（-0.000031）、Decision-Transformer/side_encroachment（-0.000045）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.000361）、Frenet-Lattice/two_vehicle_unsignalized_intersection（-0.008111）、PPO-MD/two_vehicle_t_junction_merge（-0.009312）、MC-PPO/cut_out_rear_gap（-0.000188）、MC-PPO/side_encroachment（-0.000011）、Social-DDQN/cut_in_onset（-0.001049）、Social-DDQN/side_encroachment（-0.000034）、Beam-Search/cut_in_onset（-0.003404）、IDM-MOBIL/car_following_braking_onset（-0.000007）、Linear-MPC/car_following_braking_onset（-0.000007）、Linear-MPC/cut_in_onset（-0.000157）、Nonlinear-MPC/car_following_braking_onset（-0.000020）、Nonlinear-MPC/cut_in_onset（-0.000306）、Nonlinear-MPC/cut_out_rear_gap（-0.001785）、PPO/cut_in_onset（-0.003230）、PPO/cut_out_rear_gap（-0.000008）

## 正常稀疏 · 43 项任务 / 17 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|43/17|0.58193184|0.58002001|+0.00191183|[-0.00027145, +0.00559427]|0.2932739258|0.5865478516|25/4/14|PPO-MD/ramp_arrival_strata -0.007386|
|Ours − full_var_lq|R(100)|43/17|0.60734357|0.60482372|+0.00251985|[-0.00019496, +0.00643487]|0.1362304688|0.2724609375|11/24/8|CBF-QP/ramp_arrival_strata -0.009877|
|Ours − full_var_lq|R_UU(100)|43/17|0.60264590|0.60160784|+0.00103806|[-0.00270400, +0.00593008]|0.734161377|0.734161377|10/14/19|CBF-QP/ramp_arrival_strata -0.020408|
|Ours − full_var_lq|Cluster@100|43/17|0.80535489|0.77814645|+0.02720844|[+0.01184736, +0.04304223]|0.00439453125|0.0087890625|14/25/4|CBF-QP/two_vehicle_t_junction_merge -0.085714|
|Ours − full_var_lq|NLL@20|43/17|0.10990819|0.10990819|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/43/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − full_var_lq|Brier@20|43/17|0.02696392|0.02696392|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/43/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|AURC|43/17|0.58193184|0.58025495|+0.00167689|[-0.00172588, +0.00638098]|0.5896759033|0.5896759033|22/2/19|Linear-MPC/cut_out_rear_gap -0.019138|
|Ours − prob_ucb|R(100)|43/17|0.60734357|0.60611369|+0.00122988|[-0.00222830, +0.00572911]|0.7265625|0.7265625|12/21/10|CCPPO/two_vehicle_unprotected_left_turn -0.033333|
|Ours − prob_ucb|R_UU(100)|43/17|0.60264590|0.60613478|-0.00348888|[-0.00757095, +0.00157899]|0.1784210205|0.356842041|10/9/24|CCPPO/two_vehicle_unprotected_left_turn -0.051613|
|Ours − prob_ucb|Cluster@100|43/17|0.80535489|0.84305680|-0.03770191|[-0.06089200, -0.01558335]|0.00471496582|0.0087890625|11/15/17|Beam-Search/car_following_braking_onset -0.120000|
|Ours − prob_ucb|NLL@20|43/17|0.10990819|0.10990819|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/43/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|Brier@20|43/17|0.02696392|0.02696392|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/43/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − latent_greedy|AURC|43/17|0.58193184|0.57817181|+0.00376003|[+0.00103150, +0.00722398]|0.01281738281|0.03845214844|26/4/13|COptiDICE/two_vehicle_t_junction_merge -0.014442|
|Ours − latent_greedy|R(100)|43/17|0.60734357|0.60141563|+0.00592794|[+0.00219076, +0.01014724]|0.00732421875|0.02197265625|18/17/8|COptiDICE/two_vehicle_t_junction_merge -0.027338|
|Ours − latent_greedy|R_UU(100)|43/17|0.60264590|0.59487116|+0.00777473|[+0.00298134, +0.01343851]|0.002960205078|0.008880615234|26/7/10|CBF-QP/ramp_arrival_strata -0.028571|
|Ours − latent_greedy|Cluster@100|43/17|0.80535489|0.77232323|+0.03303166|[+0.01772607, +0.04830365]|0.000732421875|0.002197265625|20/17/6|CBF-QP/two_vehicle_t_junction_merge -0.085714|
|Ours − latent_greedy|NLL@20|43/17|0.10990819|0.10990819|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/43/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − latent_greedy|Brier@20|43/17|0.02696392|0.02696392|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/43/0|CBF-QP/ramp_arrival_strata +0.000000|

### AURC 受损任务

- Ours − full_var_lq　CBF-QP/ramp_arrival_strata（-0.003920）、CBF-QP/two_vehicle_t_junction_merge（-0.000262）、CBF-QP/two_vehicle_unsignalized_intersection（-0.000526）、CCPPO/two_vehicle_unprotected_left_turn（-0.000238）、CCPPO/two_vehicle_unsignalized_intersection（-0.002200）、CL-PPO/two_vehicle_unprotected_left_turn（-0.002418）、Decision-Transformer/cut_in_onset（-0.000302）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.000103）、Frenet-Lattice/two_vehicle_unprotected_left_turn（-0.000208）、IDM-MD/two_vehicle_unsignalized_intersection（-0.000287）、PPO-MD/ramp_arrival_strata（-0.007386）、PPO-MD/two_vehicle_t_junction_merge（-0.002989）、IDM-MOBIL/cut_out_rear_gap（-0.002688）、Linear-MPC/cut_out_rear_gap（-0.000443）
- Ours − prob_ucb　CBF-QP/two_vehicle_unprotected_left_turn（-0.006445）、CCPPO/two_vehicle_t_junction_merge（-0.000250）、CCPPO/two_vehicle_unprotected_left_turn（-0.012321）、CCPPO/two_vehicle_unsignalized_intersection（-0.009075）、CL-PPO/two_vehicle_unprotected_left_turn（-0.000842）、CL-PPO/two_vehicle_unsignalized_intersection（-0.007148）、COptiDICE/ramp_arrival_strata（-0.000713）、COptiDICE/two_vehicle_t_junction_merge（-0.012140）、COptiDICE/two_vehicle_unsignalized_intersection（-0.000030）、Decision-Transformer/car_following_braking_onset（-0.000056）、Macro-DQN/ramp_arrival_strata（-0.007609）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.000838）、PPO-MD/ramp_arrival_strata（-0.013773）、PPO-MD/two_vehicle_unsignalized_intersection（-0.000253）、IDM-MOBIL/cut_out_rear_gap（-0.010394）、Linear-MPC/cut_in_onset（-0.000679）、Linear-MPC/cut_out_rear_gap（-0.019138）、Nonlinear-MPC/car_following_braking_onset（-0.000106）、UCT/car_following_braking_onset（-0.000089）
- Ours − latent_greedy　CBF-QP/ramp_arrival_strata（-0.000216）、CBF-QP/two_vehicle_unprotected_left_turn（-0.000449）、CL-PPO/two_vehicle_unprotected_left_turn（-0.003234）、SAC/car_following_braking_onset（-0.000012）、COptiDICE/two_vehicle_t_junction_merge（-0.014442）、Decision-Transformer/car_following_braking_onset（-0.000031）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.000361）、Frenet-Lattice/two_vehicle_unsignalized_intersection（-0.008111）、PPO-MD/two_vehicle_t_junction_merge（-0.009312）、IDM-MOBIL/car_following_braking_onset（-0.000007）、Linear-MPC/car_following_braking_onset（-0.000007）、Linear-MPC/cut_in_onset（-0.000157）、Nonlinear-MPC/car_following_braking_onset（-0.000020）

## 错配 · 74 项任务 / 20 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|74/20|0.41178409|0.41112755|+0.00065655|[-0.00005403, +0.00160286]|0.169708252|0.169708252|31/18/25|CCPPO/two_vehicle_unprotected_left_turn -0.004464|
|Ours − full_var_lq|R(100)|74/20|0.43117195|0.42987210|+0.00129984|[+0.00014351, +0.00266938]|0.05261230469|0.05261230469|17/45/12|CCPPO/two_vehicle_t_junction_merge -0.006667|
|Ours − full_var_lq|R_UU(100)|74/20|0.43200777|0.43084047|+0.00116730|[-0.00000133, +0.00237097]|0.08277130127|0.08277130127|29/20/25|Beam-Search/car_following_braking_onset -0.009231|
|Ours − full_var_lq|Cluster@100|74/20|0.71620076|0.71257099|+0.00362977|[-0.00013881, +0.00771979]|0.09326171875|0.09326171875|13/53/8|Macro-DQN/two_vehicle_unsignalized_intersection -0.054545|
|Ours − full_var_lq|NLL@20|74/20|0.24090839|0.24090839|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − full_var_lq|Brier@20|74/20|0.06917081|0.06917081|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/74/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|
|Ours − latent_greedy|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|

### AURC 受损任务

- Ours − full_var_lq　CBF-QP/two_vehicle_unprotected_left_turn（-0.004375）、CBF-QP/two_vehicle_unsignalized_intersection（-0.000285）、CCPPO/ramp_arrival_strata（-0.000116）、CCPPO/two_vehicle_unprotected_left_turn（-0.004464）、CCPPO/two_vehicle_unsignalized_intersection（-0.003825）、CL-PPO/two_vehicle_unsignalized_intersection（-0.002031）、SAC/cut_in_onset（-0.000264）、SAC/cut_out_rear_gap（-0.000007）、COptiDICE/two_vehicle_t_junction_merge（-0.000009）、COptiDICE/two_vehicle_unsignalized_intersection（-0.000240）、Decision-Transformer/side_encroachment（-0.000044）、Macro-DQN/ramp_arrival_strata（-0.000924）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.001289）、IDM-MD/two_vehicle_unsignalized_intersection（-0.000043）、PPO-MD/ramp_arrival_strata（-0.002000）、PPO-MD/two_vehicle_t_junction_merge（-0.001286）、PPO-MD/two_vehicle_unprotected_left_turn（-0.002694）、MC-PPO/cut_out_rear_gap（-0.001347）、Social-DDQN/cut_in_onset（-0.002199）、Social-DDQN/cut_out_rear_gap（-0.000503）、Beam-Search/car_following_braking_onset（-0.000014）、FVDM-Lane/cut_out_rear_gap（-0.001054）、Nonlinear-MPC/cut_in_onset（-0.000252）、Nonlinear-MPC/cut_out_rear_gap（-0.003995）、PPO/side_encroachment（-0.000007）

## 错配多源 · 56 项任务 / 15 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|56/15|0.35967677|0.35877611|+0.00090066|[-0.00002011, +0.00214171]|0.1351928711|0.1351928711|24/18/14|CBF-QP/two_vehicle_unprotected_left_turn -0.004375|
|Ours − full_var_lq|R(100)|56/15|0.36133692|0.35997200|+0.00136492|[+0.00014782, +0.00303707]|0.064453125|0.064453125|11/38/7|Decision-Transformer/cut_out_rear_gap -0.003077|
|Ours − full_var_lq|R_UU(100)|56/15|0.36524790|0.36397646|+0.00127144|[+0.00004566, +0.00261722]|0.08642578125|0.08642578125|23/13/20|Beam-Search/car_following_braking_onset -0.009231|
|Ours − full_var_lq|Cluster@100|56/15|0.70524421|0.70099542|+0.00424879|[+0.00049073, +0.00825042]|0.0615234375|0.0615234375|11/38/7|Linear-MPC/cut_in_onset -0.053333|
|Ours − full_var_lq|NLL@20|56/15|0.24137212|0.24137212|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/56/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − full_var_lq|Brier@20|56/15|0.07119623|0.07119623|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/56/0|CBF-QP/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|
|Ours − latent_greedy|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|

### AURC 受损任务

- Ours − full_var_lq　CBF-QP/two_vehicle_unprotected_left_turn（-0.004375）、CBF-QP/two_vehicle_unsignalized_intersection（-0.000285）、SAC/cut_in_onset（-0.000264）、SAC/cut_out_rear_gap（-0.000007）、Decision-Transformer/side_encroachment（-0.000044）、IDM-MD/two_vehicle_unsignalized_intersection（-0.000043）、MC-PPO/cut_out_rear_gap（-0.001347）、Social-DDQN/cut_in_onset（-0.002199）、Social-DDQN/cut_out_rear_gap（-0.000503）、Beam-Search/car_following_braking_onset（-0.000014）、FVDM-Lane/cut_out_rear_gap（-0.001054）、Nonlinear-MPC/cut_in_onset（-0.000252）、Nonlinear-MPC/cut_out_rear_gap（-0.003995）、PPO/side_encroachment（-0.000007）

## 错配单源 · 18 项任务 / 5 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|18/5|0.56810605|0.56818185|-0.00007580|[-0.00056044, +0.00037668]|0.875|0.875|7/0/11|CCPPO/two_vehicle_unprotected_left_turn -0.004464|
|Ours − full_var_lq|R(100)|18/5|0.64067702|0.63957240|+0.00110462|[-0.00165898, +0.00340712]|0.4375|0.4375|6/7/5|CCPPO/two_vehicle_t_junction_merge -0.006667|
|Ours − full_var_lq|R_UU(100)|18/5|0.63228740|0.63143250|+0.00085490|[-0.00205322, +0.00376303]|0.5625|0.5625|6/7/5|CCPPO/two_vehicle_unprotected_left_turn -0.006452|
|Ours − full_var_lq|Cluster@100|18/5|0.74907043|0.74729770|+0.00177273|[-0.00818182, +0.01350000]|1|1|2/15/1|Macro-DQN/two_vehicle_unsignalized_intersection -0.054545|
|Ours − full_var_lq|NLL@20|18/5|0.23951719|0.23951719|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/18/0|CCPPO/ramp_arrival_strata +0.000000|
|Ours − full_var_lq|Brier@20|18/5|0.06309455|0.06309455|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/18/0|CCPPO/ramp_arrival_strata +0.000000|
|Ours − prob_ucb|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|
|Ours − latent_greedy|未封存该错配臂|0/0|—|—|—|—|—|—|—|—|

### AURC 受损任务

- Ours − full_var_lq　CCPPO/ramp_arrival_strata（-0.000116）、CCPPO/two_vehicle_unprotected_left_turn（-0.004464）、CCPPO/two_vehicle_unsignalized_intersection（-0.003825）、CL-PPO/two_vehicle_unsignalized_intersection（-0.002031）、COptiDICE/two_vehicle_t_junction_merge（-0.000009）、COptiDICE/two_vehicle_unsignalized_intersection（-0.000240）、Macro-DQN/ramp_arrival_strata（-0.000924）、Macro-DQN/two_vehicle_unprotected_left_turn（-0.001289）、PPO-MD/ramp_arrival_strata（-0.002000）、PPO-MD/two_vehicle_t_junction_merge（-0.001286）、PPO-MD/two_vehicle_unprotected_left_turn（-0.002694）

## 自然全量 · 48 项任务 / 8 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|NLL@20|48/8|0.27157627|0.27157627|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|Brier@20|48/8|0.08033818|0.08033818|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|命中数|48/8|95.03750000|94.92916667|+0.10833333|[-0.01250000, +0.23333333]|0.1875|0.5625|16/24/8|PPO-MD/exiD_Merging -1.800000|
|Ours − full_var_lq|剩余池 NLL@20|48/8|0.27199388|0.27199388|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|剩余池 Brier@20|48/8|0.08049787|0.08049787|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|NLL@20|48/8|0.27157627|0.27157627|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|Brier@20|48/8|0.08033818|0.08033818|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|命中数|48/8|95.03750000|95.07500000|-0.03750000|[-0.51250000, +0.40000000]|0.90625|1|15/18/15|CCPPO/exiD_Merging -6.200000|
|Ours − prob_ucb|剩余池 NLL@20|48/8|0.27199388|0.27199388|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|剩余池 Brier@20|48/8|0.08049787|0.08049787|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|NLL@20|48/8|0.27157627|0.27157627|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|Brier@20|48/8|0.08033818|0.08033818|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|命中数|48/8|95.03750000|95.03333333|+0.00416667|[-0.32916667, +0.32500000]|1|1|13/20/15|Frenet-Lattice/inD_SCP -5.400000|
|Ours − latent_greedy|剩余池 NLL@20|48/8|0.27199388|0.27199388|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|剩余池 Brier@20|48/8|0.08049787|0.08049787|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/48/0|CBF-QP/exiD_Merging +0.000000|

### AURC 受损任务


## 自然正例 · 42 项任务 / 8 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|42/8|0.32353364|0.32244282|+0.00109083|[-0.00002133, +0.00256129]|0.1328125|0.3984375|27/2/13|CL-PPO/highD_LVD -0.007222|
|Ours − full_var_lq|R(100)|42/8|0.33032964|0.33026607|+0.00006357|[-0.00194715, +0.00215504]|0.9375|1|15/18/9|CL-PPO/highD_LVD -0.016667|
|Ours − full_var_lq|R_UU(100)|42/8|0.31392069|0.31677356|-0.00285287|[-0.00855580, +0.00111449]|0.453125|1|18/10/14|CL-PPO/highD_LVD -0.085714|
|Ours − full_var_lq|Cluster@100|42/8|0.60489938|0.60734846|-0.00244907|[-0.01105093, +0.00495833]|0.625|1|1/37/4|CCPPO/inD_LTAP -0.075000|
|Ours − full_var_lq|NLL@20|42/8|0.30419976|0.30419976|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|Brier@20|42/8|0.09108728|0.09108728|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|剩余池 NLL@20|42/8|0.30465733|0.30465733|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|剩余池 Brier@20|42/8|0.09126675|0.09126675|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|AURC|42/8|0.32353364|0.31681363|+0.00672001|[-0.00151570, +0.02129828]|0.6171875|1|20/1/21|CBF-QP/highD_CutIn -0.017404|
|Ours − prob_ucb|R(100)|42/8|0.33032964|0.33499114|-0.00466150|[-0.01343959, +0.00255363]|0.3359375|1|20/8/14|CBF-QP/highD_CutIn -0.153846|
|Ours − prob_ucb|R_UU(100)|42/8|0.31392069|0.31412992|-0.00020923|[-0.00926730, +0.00837111]|0.9765625|1|26/5/11|CL-PPO/highD_LVD -0.171429|
|Ours − prob_ucb|Cluster@100|42/8|0.60489938|0.60321465|+0.00168473|[-0.00971384, +0.01285200]|0.7265625|1|10/25/7|CBF-QP/highD_CutIn -0.200000|
|Ours − prob_ucb|NLL@20|42/8|0.30419976|0.30419976|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|Brier@20|42/8|0.09108728|0.09108728|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|剩余池 NLL@20|42/8|0.30465733|0.30465733|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|剩余池 Brier@20|42/8|0.09126675|0.09126675|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|AURC|42/8|0.32353364|0.32575582|-0.00222218|[-0.00995375, +0.00303379]|0.7578125|1|15/2/25|Frenet-Lattice/inD_SCP -0.072241|
|Ours − latent_greedy|R(100)|42/8|0.33032964|0.33508323|-0.00475359|[-0.01301853, +0.00183475]|0.3359375|1|13/12/17|Frenet-Lattice/inD_SCP -0.110345|
|Ours − latent_greedy|R_UU(100)|42/8|0.31392069|0.31301796|+0.00090272|[-0.00790624, +0.00681687]|0.8828125|1|24/7/11|Frenet-Lattice/inD_SCP -0.095000|
|Ours − latent_greedy|Cluster@100|42/8|0.60489938|0.59085145|+0.01404793|[+0.00430026, +0.02346122]|0.046875|0.140625|13/23/6|COptiDICE/inD_SCP -0.057143|
|Ours − latent_greedy|NLL@20|42/8|0.30419976|0.30419976|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|Brier@20|42/8|0.09108728|0.09108728|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|剩余池 NLL@20|42/8|0.30465733|0.30465733|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|剩余池 Brier@20|42/8|0.09126675|0.09126675|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/42/0|CBF-QP/exiD_Merging +0.000000|

### AURC 受损任务

- Ours − full_var_lq　CBF-QP/highD_CutIn（-0.003269）、CBF-QP/inD_SCP（-0.000346）、CCPPO/inD_SCP（-0.000065）、CCPPO/rounD_Roundabout（-0.000882）、CL-PPO/exiD_Merging（-0.004018）、CL-PPO/highD_LVD（-0.007222）、CL-PPO/rounD_Roundabout（-0.000625）、COptiDICE/inD_LTAP（-0.000178）、COptiDICE/inD_SCP（-0.000021）、Macro-DQN/rounD_Roundabout（-0.000018）、IDM-MD/exiD_Merging（-0.000011）、PPO-MD/exiD_Merging（-0.001290）、PPO-MD/rounD_Roundabout（-0.000958）
- Ours − prob_ucb　CBF-QP/exiD_Merging（-0.000227）、CBF-QP/highD_CutIn（-0.017404）、CBF-QP/rounD_Roundabout（-0.000601）、CCPPO/inD_LTAP（-0.001384）、CCPPO/inD_SCP（-0.000384）、CL-PPO/exiD_Merging（-0.011027）、CL-PPO/highD_LVD（-0.004479）、CL-PPO/inD_LTAP（-0.000074）、CL-PPO/rounD_Roundabout（-0.000078）、COptiDICE/highD_CutIn（-0.016500）、COptiDICE/inD_SCP（-0.000055）、COptiDICE/rounD_Roundabout（-0.000164）、Macro-DQN/highD_CutIn（-0.001419）、Frenet-Lattice/inD_LTAP（-0.002052）、Frenet-Lattice/inD_SCP（-0.008506）、IDM-MD/exiD_Merging（-0.000217）、IDM-MD/inD_SCP（-0.001398）、IDM-MD/rounD_Roundabout（-0.000272）、PPO-MD/highD_CutIn（-0.002446）、PPO-MD/inD_LTAP（-0.000187）、PPO-MD/rounD_Roundabout（-0.000073）
- Ours − latent_greedy　CBF-QP/exiD_Merging（-0.009432）、CBF-QP/rounD_Roundabout（-0.000331）、CCPPO/highD_LVD（-0.006583）、CCPPO/inD_LTAP（-0.000329）、CCPPO/inD_SCP（-0.000114）、CL-PPO/exiD_Merging（-0.017321）、CL-PPO/highD_LVD（-0.016528）、CL-PPO/inD_LTAP（-0.000833）、CL-PPO/rounD_Roundabout（-0.000742）、COptiDICE/inD_LTAP（-0.000183）、COptiDICE/inD_SCP（-0.000242）、COptiDICE/rounD_Roundabout（-0.000205）、Macro-DQN/inD_SCP（-0.000203）、Frenet-Lattice/exiD_Merging（-0.028214）、Frenet-Lattice/inD_LTAP（-0.001883）、Frenet-Lattice/inD_SCP（-0.072241）、Frenet-Lattice/rounD_Roundabout（-0.001823）、IDM-MD/exiD_Merging（-0.000174）、IDM-MD/inD_SCP（-0.001322）、IDM-MD/rounD_Roundabout（-0.000027）、PPO-MD/highD_CutIn（-0.000696）、PPO-MD/highD_LVD（-0.002988）、PPO-MD/inD_LTAP（-0.000149）、PPO-MD/inD_SCP（-0.000207）、PPO-MD/rounD_Roundabout（-0.001625）

## 自然稀疏 · 20 项任务 / 7 套 ADS

|对照|指标|任务/块|左均值|右均值|差值|95% CI|精确 p|Holm p|胜/平/负|最差任务及差值|
|---|---|---|---|---|---|---|---|---|---|---|
|Ours − full_var_lq|AURC|20/7|0.51843330|0.51568876|+0.00274454|[-0.00001557, +0.00591473]|0.171875|0.515625|13/0/7|CL-PPO/highD_LVD -0.007222|
|Ours − full_var_lq|R(100)|20/7|0.54197245|0.54227843|-0.00030598|[-0.00383758, +0.00328974]|0.90625|0.9375|7/6/7|CL-PPO/highD_LVD -0.016667|
|Ours − full_var_lq|R_UU(100)|20/7|0.54258667|0.54721563|-0.00462896|[-0.01506097, +0.00265975]|0.53125|1|8/7/5|CL-PPO/highD_LVD -0.085714|
|Ours − full_var_lq|Cluster@100|20/7|0.81448980|0.81496599|-0.00047619|[-0.00928571, +0.00952381]|1|1|1/17/2|CCPPO/exiD_Merging -0.060000|
|Ours − full_var_lq|NLL@20|20/7|0.19088351|0.19088351|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|Brier@20|20/7|0.05050887|0.05050887|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|剩余池 NLL@20|20/7|0.19157445|0.19157445|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − full_var_lq|剩余池 Brier@20|20/7|0.05077272|0.05077272|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|AURC|20/7|0.51843330|0.51038353|+0.00804977|[-0.00757263, +0.03184686]|0.796875|1|10/0/10|CBF-QP/highD_CutIn -0.017404|
|Ours − prob_ucb|R(100)|20/7|0.54197245|0.56487985|-0.02290740|[-0.05475896, +0.00514045]|0.34375|0.9375|11/2/7|CBF-QP/highD_CutIn -0.153846|
|Ours − prob_ucb|R_UU(100)|20/7|0.54258667|0.55406588|-0.01147921|[-0.03302669, +0.00758165]|0.4375|1|9/5/6|CL-PPO/highD_LVD -0.171429|
|Ours − prob_ucb|Cluster@100|20/7|0.81448980|0.82814059|-0.01365079|[-0.04444444, +0.00714286]|0.5625|1|2/15/3|CBF-QP/highD_CutIn -0.200000|
|Ours − prob_ucb|NLL@20|20/7|0.19088351|0.19088351|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|Brier@20|20/7|0.05050887|0.05050887|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|剩余池 NLL@20|20/7|0.19157445|0.19157445|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − prob_ucb|剩余池 Brier@20|20/7|0.05077272|0.05077272|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|AURC|20/7|0.51843330|0.51684692|+0.00158638|[-0.01361250, +0.01815975]|0.71875|1|9/0/11|Frenet-Lattice/inD_SCP -0.072241|
|Ours − latent_greedy|R(100)|20/7|0.54197245|0.54969260|-0.00772015|[-0.02027984, +0.00334853]|0.3125|0.9375|5/6/9|Frenet-Lattice/inD_SCP -0.110345|
|Ours − latent_greedy|R_UU(100)|20/7|0.54258667|0.54485245|-0.00226578|[-0.01577801, +0.00818270]|0.78125|1|7/6/7|Frenet-Lattice/inD_SCP -0.095000|
|Ours − latent_greedy|Cluster@100|20/7|0.81448980|0.79933107|+0.01515873|[+0.00569048, +0.02500000]|0.125|0.375|4/15/1|Macro-DQN/exiD_Merging -0.016667|
|Ours − latent_greedy|NLL@20|20/7|0.19088351|0.19088351|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|Brier@20|20/7|0.05050887|0.05050887|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|剩余池 NLL@20|20/7|0.19157445|0.19157445|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|
|Ours − latent_greedy|剩余池 Brier@20|20/7|0.05077272|0.05077272|+0.00000000|[+0.00000000, +0.00000000]|1|1|0/20/0|CBF-QP/exiD_Merging +0.000000|

### AURC 受损任务

- Ours − full_var_lq　CBF-QP/highD_CutIn（-0.003269）、CCPPO/rounD_Roundabout（-0.000882）、CL-PPO/exiD_Merging（-0.004018）、CL-PPO/highD_LVD（-0.007222）、CL-PPO/rounD_Roundabout（-0.000625）、PPO-MD/exiD_Merging（-0.001290）、PPO-MD/rounD_Roundabout（-0.000958）
- Ours − prob_ucb　CBF-QP/exiD_Merging（-0.000227）、CBF-QP/highD_CutIn（-0.017404）、CL-PPO/exiD_Merging（-0.011027）、CL-PPO/highD_LVD（-0.004479）、CL-PPO/rounD_Roundabout（-0.000078）、COptiDICE/highD_CutIn（-0.016500）、Macro-DQN/highD_CutIn（-0.001419）、Frenet-Lattice/inD_SCP（-0.008506）、PPO-MD/highD_CutIn（-0.002446）、PPO-MD/rounD_Roundabout（-0.000073）
- Ours − latent_greedy　CBF-QP/exiD_Merging（-0.009432）、CCPPO/highD_LVD（-0.006583）、CL-PPO/exiD_Merging（-0.017321）、CL-PPO/highD_LVD（-0.016528）、CL-PPO/rounD_Roundabout（-0.000742）、Frenet-Lattice/exiD_Merging（-0.028214）、Frenet-Lattice/inD_SCP（-0.072241）、Frenet-Lattice/rounD_Roundabout（-0.001823）、PPO-MD/highD_CutIn（-0.000696）、PPO-MD/highD_LVD（-0.002988）、PPO-MD/rounD_Roundabout（-0.001625）

