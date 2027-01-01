# 自然驾驶数据集

四个数据集按整段原始录像划分训练、验证和测试集，不跨集合复用同一录像的帧或窗口。帧率均为 25 Hz。轨迹、底图、地图和预处理数组只保存在本地，Git 仅收录本说明。

| 数据集 | 录像 | 场景 | 本文读取的材料 |
|---|---:|---|---|
| highD | 60 | 高速直道跟驰、切入与切出 | `prepared/` 中的片段和状态数组，`data/` 中的原始轨迹和底图 |
| exiD | 93 | 高速匝道合流 | `data/` 中的轨迹、车辆与录像元数据 |
| inD | 33 | 无信号交叉口直行、左转 | 同上 |
| rounD | 24 | 多车道环岛 | 同上 |

## 复算输入

- `highD/prepared/scenario_conditions/dataset.npz` 提供片段编号、录像划分、车辆尺寸与特征。用 `dataset_schema.json`、`driver_behavior/manifest.json` 和 `prepared/data_usage_audit.json` 核对划分。
- `highD/prepared/sequence_cache/` 下的 `sequence_id.npy` 和 `split_index.npy` 与片段逐行对应。`agent_states.npy` 和 `agent_valid.npy` 保存状态与有效性。读取时保留原始帧序。
- 其余三域按录像编号读取 `NN_tracks.csv`、`NN_tracksMeta.csv` 和 `NN_recordingMeta.csv`。原始底图和路网沿用发布方命名。
- 被动暴露分析由 [naturalistic_exposure.py](../experiments/manifold_transfer/naturalistic_exposure.py) 执行。[naturalistic_gmm.py](../experiments/manifold_transfer/naturalistic_gmm.py) 生成四域联合密度模型，按录像验证样本归属。两者使用不同的统计口径。
- 完整复算直接读取已封存的 `highD/prepared/` 数组与 `exiD/inD/rounD` 原始 CSV 轨迹，无需重新执行离线片段提取。

## 论文取数边界

联合 GMM 用验证录像选型，再用训练和验证录像重拟合。六类场景经观测支撑截断、物理映射、参数域约束、去重和可执行性筛选形成条件候选池。独立测试录像只用于事后评价。分位盒覆盖率、联合高密度区覆盖率和主动搜索的碰撞命中数分别统计。

宽域暴露加权使用原宽域候选池。被动重加权只改变计分，主动倾斜改变下一次选择。两项均与上述条件候选池实验分列。

## 原始数据的使用条件

以下条件随 inD（ika）、exiD（fka）和 rounD（fka）的原始数据发布。引用时按使用的数据集选取其发布方指定的引文。

This dataset is made freely available to academic and non-academic entities for non-commercial purposes such as academic research, teaching or scientific publications. Permission is granted to use the data given that you agree:
* That the dataset comes "AS IS", without express or implied warranty. Although every effort has been made to ensure accuracy, the provider do not accept any responsibility for errors or omissions.
* That you include a reference to the dataset in any work that makes use of the dataset. For research papers, cite our preferred publication as listed on our website; for other media cite our preferred publication as listed on our website or link to the dataset website.
* That you do not distribute this dataset or modified versions. It is permissible to distribute derivative works in as far as they are abstract representations of this dataset (such as models trained on it or additional annotations that do not directly include any of our data) and do not allow to recover the dataset or something similar in character.
* That you may not use the dataset or any derivative work for commercial purposes as, for example, licensing or selling the data, or using the data with a purpose to procure a commercial gain.
* That all rights not expressly granted to you are reserved by us.
