# 公开来源学习型 ADS 的正式实验扩展

三项通过独立驾驶验收的策略各自在四类 HighwayEnv 场景执行 2,000 个预登记目标坐标，共 24,000 条原生轨迹。每个场景–目标使用同一组 200 条付费目标反馈与 1,800 条留出真值，比较 Target-only GP、Pooled historical GP 和 `Ours method`；检查点为 K=0、5、10、20、50、100、200。[实验规范](../../docs/experiment_plan.md) · [三项策略的来源与驾驶验收](qualification/README.md) · [完整复算数据](reports/summary.json)

OnlineMC PPO 使用作者发布的 PPO 权重及 Maude 安全屏蔽；Social Attention DDQN 使用公开注意力架构、在本地独立开发课程训练的权重；Highway Decision Transformer 使用公开序列策略架构、以冻结 DQN 的 500 幕开发示范训练的权重。后两项是公开方法的本地训练实例，不是作者发布的预训练权重。三项均以已验收权重冻结后覆盖四类正式场景。

## 完整结果

下表的碰撞数以每任务 2,000 条原生执行为分母。ΔNLL = Target-only − Ours，ΔRecall@100 = Ours − Target-only；两列均对 K={5,10,20,50} 等权平均，正值表示本文方法较好。Recall@100 的分母是 1,800 条留出记录中的全部碰撞；碰撞多的任务，其可达上限低于 1。36 条方法轨迹的 252 个检查点均有有限的 NLL、Brier、Recall@100、AUROC、AUPRC 和 ECE。逐 K 的三个方法原始指标、反馈账本和资源记录保存在 `k_shot/<ADS>/<场景>/11/`。

| ADS | 场景 | 碰撞数 | 留出碰撞 | Recall@100 上限 | ΔNLL | ΔRecall@100 |
|---|---|---:|---:|---:|---:|---:|
| OnlineMC PPO | 跟车制动 | 314 | 287 | 0.348 | +0.2877 | +0.1341 |
| OnlineMC PPO | 受限切入 | 211 | 193 | 0.518 | +0.0797 | +0.0402 |
| OnlineMC PPO | 切出露障 | 944 | 860 | 0.116 | +0.0184 | −0.0061 |
| OnlineMC PPO | 侧向侵入 | 973 | 872 | 0.115 | +0.3050 | +0.0172 |
| Social Attention DDQN | 跟车制动 | 824 | 737 | 0.136 | +0.1562 | +0.0329 |
| Social Attention DDQN | 受限切入 | 822 | 743 | 0.135 | −0.0129 | −0.0074 |
| Social Attention DDQN | 切出露障 | 1,337 | 1,203 | 0.083 | +0.0411 | −0.0058 |
| Social Attention DDQN | 侧向侵入 | 1,329 | 1,198 | 0.083 | +0.1831 | +0.0123 |
| Decision Transformer | 跟车制动 | 179 | 166 | 0.602 | +0.2976 | +0.3268 |
| Decision Transformer | 受限切入 | 151 | 136 | 0.735 | +0.2115 | +0.3879 |
| Decision Transformer | 切出露障 | 65 | 61 | 1.000 | +0.1680 | +0.3770 |
| Decision Transformer | 侧向侵入 | 953 | 858 | 0.117 | +0.2262 | +0.0230 |

每个目标先在四个场景内按四个少反馈 K 等权平均，再对四场景等权平均。下表同时给出与 Pooled historical GP 的差值；NLL 列是对照减本文方法，Recall@100 列是本文方法减对照。

| ADS | 相对 Target-only ΔNLL | 相对 Target-only ΔRecall@100 | 相对 Pooled ΔNLL | 相对 Pooled ΔRecall@100 |
|---|---:|---:|---:|---:|
| OnlineMC PPO | +0.1727 | +0.0463 | +0.2800 | −0.0083 |
| Social Attention DDQN | +0.0918 | +0.0080 | +0.4449 | +0.0155 |
| Decision Transformer | +0.2258 | +0.2787 | +0.1899 | +0.0710 |

为区分“加入目标反馈后的自身变化”和“相对对照的收益”，下表将本文方法各 K 与自己的 K=0 比较，并在同一目标的四场景等权平均。ΔNLL 与 ΔBrier 为 K=0 减 K，ΔRecall@100 为 K 减 K=0；正值分别表示概率误差下降或排序召回上升。场景内的负值仍保留在原始指标和上述逐场景比较中。

| ADS | K | 自身 ΔNLL | 自身 ΔBrier | 自身 ΔRecall@100 |
|---|---:|---:|---:|---:|
| OnlineMC PPO | 5 | +0.1042 | +0.0404 | +0.0352 |
| OnlineMC PPO | 10 | +0.1698 | +0.0711 | +0.0062 |
| OnlineMC PPO | 20 | +0.2183 | +0.0874 | +0.0368 |
| OnlineMC PPO | 50 | +0.2582 | +0.1004 | +0.0289 |
| OnlineMC PPO | 100 | +0.3012 | +0.1146 | +0.0787 |
| OnlineMC PPO | 200 | +0.3439 | +0.1282 | +0.0933 |
| Social Attention DDQN | 5 | +0.0663 | +0.0340 | +0.0129 |
| Social Attention DDQN | 10 | +0.1236 | +0.0590 | +0.0182 |
| Social Attention DDQN | 20 | +0.1852 | +0.0837 | +0.0252 |
| Social Attention DDQN | 50 | +0.2386 | +0.1063 | +0.0274 |
| Social Attention DDQN | 100 | +0.2773 | +0.1220 | +0.0272 |
| Social Attention DDQN | 200 | +0.3233 | +0.1412 | +0.0259 |
| Decision Transformer | 5 | +0.1200 | +0.0421 | +0.1062 |
| Decision Transformer | 10 | +0.2076 | +0.0755 | +0.0866 |
| Decision Transformer | 20 | +0.2467 | +0.0872 | +0.0686 |
| Decision Transformer | 50 | +0.2830 | +0.0958 | +0.1011 |
| Decision Transformer | 100 | +0.3024 | +0.1000 | +0.1006 |
| Decision Transformer | 200 | +0.3295 | +0.1066 | +0.1233 |

本文方法相对 Target-only 在 12 个任务中的 11 个降低早期 NLL，在 9 个提高早期 Recall@100。Social Attention DDQN 的切入任务两项均退化，切出任务排序也退化；OnlineMC PPO 的切出任务排序小幅退化。三项目标的反馈与风险排序并不共享同一收益模式。Pooled historical GP 在 Decision Transformer 跟车任务有更低的 NLL；OnlineMC PPO 切入任务的 Pooled Recall@100 也高于本文方法。完整结果须结合[统一 12-ADS 预测热图](../../figures/lifelong_transfer/prediction_gain_heatmaps.png)阅读，不从单项领先推断全部场景领先。

同坐标配对原生执行显示失效边界确有变化：Social Attention DDQN 的切入场景有 622 个仅该 ADS 碰撞、284 个仅原 PPO 碰撞；Decision Transformer 的切出场景分别为 14 和 1,785 个。四场景的碰撞基数跨 65–1,337，并不能将迁移差异单独归因为场景整体难度。全部新目标相对原 PPO 与修订 DQN 的配对计数见[汇总](reports/summary.json)；这些计数描述响应差异，不单独构成机制因果证据。Decision Transformer 与冻结 DQN 示范存在训练依赖，结果按此来源条件解释。

上述 E01 曲线评价概率预测和留出集排序；固定预算内的实际碰撞发现与动态混合权重消融见下文两节。每任务只有一个冻结 ADS 与一个共同反馈顺序；上表的任务计数不作为跨策略总体显著性推断。

## 预算主动发现追加实验

公开三目标 E02 的 84 条结果已全部通过独立验收。每 200 次查询，本文方法平均发现 162.50 个碰撞，相对 Target-only、Pooled、固定先验分别多发现 2.67、20.33、53.67 个。相对 Target-only 的任务胜 / 平 / 负为 7 / 1 / 4；OnlineMC PPO 的四场景均值退化 6.50 个。在原八目标均安全、公开目标碰撞的区域，本文方法平均发现 1.83 个，低于 Target-only 的 16.42 个。完整发现曲线、区域分解、负结果与成本见 [E02 结果](budget_discovery/README.md)。

## 动态混合权重追加实验

公开三目标的 E03 已完成 12 对共同反馈预测评价及 12 对预算选例，全部通过独立核验。动态版在 12/12 任务上降低少反馈留出 NLL 和逐次查询前 NLL，平均分别降低 0.01854 和 0.02501；留出 Brier 为 11 改善、1 退化。预算选例的四场景平均碰撞差值依 ADS 为 −0.25、+3.75、0.00，分别对应 OnlineMC PPO、Social Attention DDQN 和 Decision Transformer。完整分数、权重演化、负结果与成本见 [E03 结果](weight_adaptation/README.md)。

公开队列另完成两个原生驾驶案例和 12 对低 RSS 裕度切片。动态／冻结权重分别在 200 次查询内平均覆盖 44.75／42.33 个低裕度用例，平均首次命中位置为 16.67／21.58。[驾驶案例](budget_discovery/README.md#两个原生驾驶案例) · [RSS 切片](weight_adaptation/README.md#低-rss-裕度覆盖)

## 任务间知识积累

公开三目标 E05 已完成 72 个结果位置和 8 次共享模型更新。追加来源相对固定历史平均 ΔAUC 为 −0.092，16 对为 2 升 / 1 平 / 13 降。更新共享模型相对追加来源平均 ΔAUC 为 +1.183，8 对为 7 升 / 0 平 / 1 降，预算末平均 ΔC(200) 为 −0.25。[E05 结果与科研图](knowledge_accumulation/README.md)

## Social Attention DDQN 固定套件回归

40,000 条固定套件响应和五方法 60 条回放均已独立验收。相对交通属性 SPECTRE，本文方法在 12 对上均降低 Q₉₀，节省查询数中位数为 402.5。16 轮均沿用 h0 权重，固定套件碰撞标签逐例一致，新增与消除碰撞均为零。[固定套件回归结果](policy_regression/README.md)

## 复算与资源

原 E01 历史响应和风险模型保持冻结。旧模型训练时的源码指纹与当前实现不同；扩展入口核对权重结构、历史来源指纹、训练报告及数值有限性，并用原 PPO 跟车封存任务复算三方法七个 K：查询顺序一致，NLL 最大绝对差为 3.61×10⁻¹⁶，Recall@100 完全一致，逐点概率最大绝对差为 2.51×10⁻¹⁴。[控制复算](reports/original_task_replay.json) · [固定扩展协议](reports/protocol.json)

12 个任务的方法运行成本按各方法的执行记录求和，物理采集及 ADS 训练成本另计。CPU 内存峰值与 GPU 显存峰值分别列出；不同设备的耗时不直接解释为算法效率差异。

| 方法 | 设备 | 12 任务墙钟和 | 单任务墙钟中位数 | 最大采样 CPU 内存 | 最大 CUDA 分配 |
|---|---|---:|---:|---:|---:|
| Target-only GP | CPU | 703.2 s | 63.8 s | 763.4 MB | 0 MB |
| Pooled historical GP | CUDA | 422.8 s | 34.6 s | 1,104.0 MB | 207.6 MB |
| Ours method | CPU | 1,225.6 s | 90.8 s | 788.3 MB | 0 MB |

[运行入口](../../experiments/public_ads/evaluate_e01.py)支持按 ADS、场景和方法恢复；统一正式图表由 [plotting/lifelong.py](../../experiments/plotting/lifelong.py) 输出 600 dpi PNG。原生执行库位于 `physical/target/`，每条记录保存坐标、碰撞与 RSS 反馈、完整原生轨迹和事件；`calls.jsonl` 与各 `manifest.json` 记录执行身份和补采状态。历史风险权重从原 E01 目录加载，本扩展不重新训练初始历史模型。
