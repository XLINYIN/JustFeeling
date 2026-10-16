# AoR8 称量智能体

这是 0.6 mm 粒子的 AoR8 称量版本，observation 维度为 8。

- 动作范围：Shake 2–15 mm，速度 0.10–0.25 m/s，下倾角 0–30°，Roll 0–15°。
- 训练配置：configs/aor_observation.json。
- policy checkpoint：checkpoints/sac_shared.pt。
- 性能和 checkpoint 哈希：见 PERFORMANCE.md。

本分支只发布称量环境、SAC 称量代码、配置和 USD 场景。感知实现、endpoint 记录与采集代码、感知 checkpoint、日志和 deployment 不在本分支。配置中的 EXTERNAL_* 路径需要在外部运行环境中替换。

