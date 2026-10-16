# JustFeeling weighing agents

This `main` branch is intentionally kept as a directory of pointers. The
three 0.6 mm powder weighing agents are organized by observation type and
action range:

| Branch | Observation | Action range |
| --- | --- | --- |
| `aor8-shake2-15mm-incline0-30` | AoR observation, 8D | Shake 2–15 mm, incline 0–30°, speed 0.10–0.25 m/s, roll 0–15° |
| `latent16-shake2-15mm-incline0-30` | Latent16 observation, 24D | Shake 2–15 mm, incline 0–30°, speed 0.10–0.25 m/s, roll 0–15° |
| `latent16-shake2-25mm-incline0-30` | Latent16 observation, 24D | Shake 2–25 mm, incline 0–30°, speed 0.10–0.25 m/s, roll 0–15° |

Each branch contains the weighing environment, policy/training code, the
matching experiment configuration, and the required USD scene assets.

Each branch also carries the policy checkpoints available for its selected
training run. See [the performance comparison](PERFORMANCE_COMPARISON.md) and
the branch-level performance files for checkpoint hashes and metrics:

- [AoR8 performance](https://github.com/XLINYIN/JustFeeling/blob/aor8-shake2-15mm-incline0-30/PERFORMANCE.md)
- [Latent16 narrow-action performance](https://github.com/XLINYIN/JustFeeling/blob/latent16-shake2-15mm-incline0-30/PERFORMANCE.md)
- [Latent16 wide-action performance](https://github.com/XLINYIN/JustFeeling/blob/latent16-shake2-25mm-incline0-30/PERFORMANCE.md)

Perception implementations, endpoint data collection code and records,
perception checkpoints, logs, deployment code, and the unfinished
`AoR8TrueAction` variant are intentionally outside this release. The selected
weighing policy checkpoints are included in the three version branches.

The branch-specific `RELEASE_SCOPE.md` files describe the external runtime
inputs that must be mounted before training or evaluation.

---

# 中文翻译

## JustFeeling 称量智能体

`main` 分支只保留分支索引。三个 0.6 mm 粒子称量智能体按 observation 类型和动作范围组织：

| 分支 | Observation | 动作范围 |
| --- | --- | --- |
| `aor8-shake2-15mm-incline0-30` | AoR observation，8 维 | Shake 2–15 mm，下倾角 0–30°，速度 0.10–0.25 m/s，Roll 0–15° |
| `latent16-shake2-15mm-incline0-30` | Latent16 observation，24 维 | Shake 2–15 mm，下倾角 0–30°，速度 0.10–0.25 m/s，Roll 0–15° |
| `latent16-shake2-25mm-incline0-30` | Latent16 observation，24 维 | Shake 2–25 mm，下倾角 0–30°，速度 0.10–0.25 m/s，Roll 0–15° |

每个分支包含称量环境、策略/训练代码、对应实验配置和所需 USD 场景资产。

每个分支还包含其训练运行中可用的称量策略 checkpoint。请参阅[性能对比](PERFORMANCE_COMPARISON.md)以及各分支的性能文件，查看 checkpoint 哈希和指标：

- [AoR8 性能](https://github.com/XLINYIN/JustFeeling/blob/aor8-shake2-15mm-incline0-30/PERFORMANCE.md)
- [Latent16 窄动作性能](https://github.com/XLINYIN/JustFeeling/blob/latent16-shake2-15mm-incline0-30/PERFORMANCE.md)
- [Latent16 宽动作性能](https://github.com/XLINYIN/JustFeeling/blob/latent16-shake2-25mm-incline0-30/PERFORMANCE.md)

感知实现、endpoint 数据采集代码和记录、感知 checkpoint、日志、deployment 代码，以及尚未完成的 `AoR8TrueAction` 版本不在本次发布中。选定的称量策略 checkpoint 已随三个版本分支发布。

各分支的 `RELEASE_SCOPE.md` 说明训练或评估前需要挂载的外部运行时输入。

---

# 中文翻译

## AoR8 称量智能体

本分支包含 0.6 mm 粒子的称量智能体，使用 8 维 AoR observation。

- Observation：当前质量比例、目标质量比例、上一次质量变化、归一化 AoR，以及前四个动作值。
- 动作：Shake 2–15 mm，速度 0.10–0.25 m/s，下倾角 0–30°，Roll 0–15°。
- 训练配置：configs/aor_observation.json。
- 运行时代码：environment/ 和 weighing/。

本分支在 checkpoints/ 下包含可用的称量策略 checkpoint。感知实现、endpoint 记录和采集代码、感知 checkpoint、日志和 deployment 代码属于外部输入。详见 PERFORMANCE.md 和 RELEASE_SCOPE.md。
