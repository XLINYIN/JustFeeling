# Latent16 weighing agent (2-25 mm)

This branch contains the trained/tested 0.6 mm LatentTrueAction weighing agent with a 24-dimensional observation.

- Observation: seven task/action-history values, a 16-dimensional latent, and the history-count ratio.
- Action: shake 2-25 mm, speed 0.10-0.25 m/s, downward incline 0-30 degrees, roll 0-15 degrees.
- Training configuration: configs/latent_observation.json.
- Runtime code: environment/ and weighing/.

The branch includes every weighing policy checkpoint available for this run
under `checkpoints/`. The local AoR8TrueAction variant with shake 2-25 mm and
incline 0-45 degrees is excluded because it has no training or test run.
Perception implementations, endpoint records and collection code, perception
checkpoints, logs, and deployment code are external inputs. See
`PERFORMANCE.md` and `RELEASE_SCOPE.md`.

---

# 中文翻译

## Latent16 称量智能体（2–25 mm）

本分支包含已训练并测试的 0.6 mm LatentTrueAction 称量智能体，使用 24 维 observation。

- Observation：7 个任务/动作历史值、16 维 latent，以及历史计数比例。
- 动作：Shake 2–25 mm，速度 0.10–0.25 m/s，下倾角 0–30°，Roll 0–15°。
- 训练配置：`configs/latent_observation.json`。
- 运行时代码：`environment/` 和 `weighing/`。

本分支在 `checkpoints/` 下包含本次运行可用的全部称量策略 checkpoint。由于本地 AoR8TrueAction（Shake 2–25 mm、下倾角 0–45°）版本没有训练或测试运行，因此不包含在本分支中。感知实现、endpoint 记录和采集代码、感知 checkpoint、日志与 deployment 代码属于外部输入。详见 `PERFORMANCE.md` 和 `RELEASE_SCOPE.md`。
