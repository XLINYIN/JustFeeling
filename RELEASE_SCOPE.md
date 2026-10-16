# Release scope: Latent16 / Shake 2–15 mm / Incline 0–30°

This branch is the 0.6 mm powder weighing agent with a 24-dimensional
observation: the seven task/action-history values, a 16-dimensional latent,
and the history-count ratio.

The action protocol is Shake 2–15 mm, speed 0.10–0.25 m/s, downward incline
0–30°, and roll 0–15°.

The available weighing policy checkpoint is included in `checkpoints/` and is
described in `PERFORMANCE.md`. The JSON configuration uses `EXTERNAL_*`
placeholders. Mount the powder catalog, endpoint records, perception
checkpoint, and training output outside this branch before running. Perception
code and endpoint records are not part of this release; `weighing/perception_adapter.py`
remains only as the weighing-side interface to that external dependency.

The endpoint-only `environment/powder_env.py` collector is intentionally not
included.

---

# 中文翻译

## 发布范围：Latent16 / Shake 2–15 mm / 下倾角 0–30°

本分支是 0.6 mm 粒子的称量智能体，使用 24 维 observation，包括 7 个任务/动作历史值、16 维 latent 和历史计数比例。

动作协议为 Shake 2–15 mm、速度 0.10–0.25 m/s、下倾角 0–30°、Roll 0–15°。

可用的称量策略 checkpoint 已包含在 `checkpoints/` 中，详见 `PERFORMANCE.md`。JSON 配置使用 `EXTERNAL_*` 占位符。运行前，请将粉末 catalog、endpoint 记录、感知 checkpoint 和训练输出挂载在本分支之外。感知代码和 endpoint 记录不属于本次发布；`weighing/perception_adapter.py` 仅作为称量侧连接外部依赖的接口。

仅用于 endpoint 的 `environment/powder_env.py` 采集器有意未包含在发布中。
