# Latent16 weighing agent (2-15 mm)

This branch contains the 0.6 mm powder weighing agent with a 24-dimensional observation.

- Observation: seven task/action-history values, a 16-dimensional latent, and the history-count ratio.
- Action: shake 2-15 mm, speed 0.10-0.25 m/s, downward incline 0-30 degrees, roll 0-15 degrees.
- Training configuration: configs/latent_observation.json.
- Runtime code: environment/ and weighing/.

The branch includes the available weighing policy checkpoint under
`checkpoints/`. Perception implementations, endpoint records and collection
code, perception checkpoints, logs, and deployment code are external inputs.
See `PERFORMANCE.md` and `RELEASE_SCOPE.md`.

---

# 中文翻译

## Latent16 称量智能体（2–15 mm）

本分支包含 0.6 mm 粒子的称量智能体，使用 24 维 observation。

- Observation：7 个任务/动作历史值、16 维 latent，以及历史计数比例。
- 动作：Shake 2–15 mm，速度 0.10–0.25 m/s，下倾角 0–30°，Roll 0–15°。
- 训练配置：`configs/latent_observation.json`。
- 运行时代码：`environment/` 和 `weighing/`。

本分支在 `checkpoints/` 下包含可用的称量策略 checkpoint。感知实现、endpoint 记录和采集代码、感知 checkpoint、日志与 deployment 代码属于外部输入。详见 `PERFORMANCE.md` 和 `RELEASE_SCOPE.md`。
