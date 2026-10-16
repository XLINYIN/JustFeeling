# Release scope: Latent16 / Shake 2–25 mm / Incline 0–30°

This branch is the 0.6 mm `LatentTrueAction` weighing agent with the same
24-dimensional observation as the narrow-action Latent16 branch.

The weighing action protocol is Shake 2–25 mm, speed 0.10–0.25 m/s, downward
incline 0–30°, and roll 0–15°. This is the wider-shake trained/tested variant;
the local AoR8TrueAction variant with a 0–45° incline is not included.

All available weighing policy checkpoints are included in `checkpoints/` and
described in `PERFORMANCE.md`. The JSON configuration uses `EXTERNAL_*`
placeholders. Mount the powder catalog, endpoint records, perception
checkpoint, and training output outside this branch before running. Perception
code and endpoint records are not part of this release; `weighing/perception_adapter.py`
remains only as the weighing-side interface to that external dependency.

The endpoint-only `environment/powder_env.py` collector is intentionally not
included.

---

# 中文翻译

## 发布范围：Latent16 / Shake 2–25 mm / 下倾角 0–30°

本分支是 0.6 mm `LatentTrueAction` 称量智能体，使用与窄动作 Latent16 分支相同的 24 维 observation。

称量动作协议为 Shake 2–25 mm、速度 0.10–0.25 m/s、下倾角 0–30°、Roll 0–15°。这是经过训练和测试的宽 Shake 版本；本地 AoR8TrueAction 的 0–45°下倾角版本不包含在内。

所有可用的称量策略 checkpoint 都包含在 `checkpoints/` 中，详见 `PERFORMANCE.md`。JSON 配置使用 `EXTERNAL_*` 占位符。运行前，请将粉末 catalog、endpoint 记录、感知 checkpoint 和训练输出挂载在本分支之外。感知代码和 endpoint 记录不属于本次发布；`weighing/perception_adapter.py` 仅作为称量侧连接外部依赖的接口。

仅用于 endpoint 的 `environment/powder_env.py` 采集器有意未包含在发布中。
