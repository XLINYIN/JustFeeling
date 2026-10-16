# Latent16 称量智能体：Shake 2–25 mm

这是已训练/测试的 0.6 mm LatentTrueAction 宽动作版本，observation 维度为 24：7 个称量状态/动作历史值、16 维 latent_z 和历史数量比例。

- 动作范围：Shake 2–25 mm，速度 0.10–0.25 m/s，下倾角 0–30°，Roll 0–15°。
- 训练配置：configs/latent_observation.json。
- 所有可用 policy checkpoint：checkpoints/。
- 性能、阶段窗口和 checkpoint 哈希：见 PERFORMANCE.md。

本分支只发布称量环境、SAC 称量代码、配置和 USD 场景。感知实现、endpoint 记录与采集代码、感知 checkpoint、日志和 deployment 不在本分支。配置中的 EXTERNAL_* 路径需要在外部运行环境中替换。没有训练/测试的 AoR8TrueAction（Incline 0–45°）不在本分支。

