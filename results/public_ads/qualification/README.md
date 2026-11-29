# 公开来源 ADS 驾驶验收

三项正式扩展目标均在统一的 HighwayEnv 20 Hz 物理、5 Hz 决策环境下通过五项独立驾驶课程：正常跟车、可避免制动、完全停车、合法换道和后车约束。同一权重及种子重复运行，策略决策、原生轨迹、终止和碰撞一致。四个开发点的原生轨迹与逐帧 GIF 已核对控制、可见性、碰撞事件、像素及帧时长。[实验计划](../../../docs/experiment_plan.md#公开来源学习型-ads-的正式扩展) · [控制器入口](../../../controllers/README.md#公开来源-highwayenv-控制器) · [GIF](../../../figures/scene_replays/public_qualification/)

| ADS | 权重来源 | 五项驾驶能力 | 四个开发点碰撞数 | 准入凭据 |
|---|---|---|---:|---|
| OnlineMC PPO | 作者公开 PPO 权重与 Maude 屏蔽 | 全部通过 | 2 | [验收](online_mc_ppo/acceptance.json) |
| Social Attention DDQN | 公开架构，本地开发课程训练 | 全部通过 | 3 | [验收](social_attention_ddqn/acceptance.json) |
| Highway Decision Transformer | 公开架构，本地 DQN 示范训练 | 全部通过 | 0 | [验收](decision_transformer/acceptance.json) |

OnlineMC 的 PPO 动作排序及 Maude 放行、拦截案例与作者代码复算一致。Social Attention DDQN 冻结于 100,000 个控制决策，邻车置换和空行扰动输出一致。Decision Transformer 使用冻结论文版 DQN 的 500 幕开发示范，训练 10,000 次更新；该目标与示范 DQN 的训练依赖在实验中单列。三项各自的 `acceptance.json` 保存权重、源码、依赖、观测及动作接口和回放散列；`qualification/` 与 `development/` 保存原生执行记录。

正式目标采集和 E01 结果见[公开目标扩展](../README.md)。
