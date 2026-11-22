# JustFeeling

粉末感知与称量智能体仓库。`main` 保留为分支索引；训练源码、配置和配套文件在对应版本分支中。

## 0.3 mm 小勺 · Original

2026-11-18 的 12,954 步版本。四个分支对应从粉末测量到真机称量的实际流程。

- [Plate4 安息角测量](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/aor)
- [8 mm 试探动作采集](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/probes)
- [五动作感知模型与配套权重](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/perception)
- [Hybrid SAC 称量训练、完整检查点和真机 Actor](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/weighing)

## 保留的 0.6 mm 版本

| 分支 | Observation | 动作范围 |
| --- | --- | --- |
| [aor8-shake2-15mm-incline0-30](https://github.com/XLINYIN/JustFeeling/tree/aor8-shake2-15mm-incline0-30) | AoR，8 维 | Shake 2–15 mm，Incline 0–30° |
| [latent16-shake2-15mm-incline0-30](https://github.com/XLINYIN/JustFeeling/tree/latent16-shake2-15mm-incline0-30) | Latent16，24 维 | Shake 2–15 mm，Incline 0–30° |
| [latent16-shake2-25mm-incline0-30](https://github.com/XLINYIN/JustFeeling/tree/latent16-shake2-25mm-incline0-30) | Latent16，24 维 | Shake 2–25 mm，Incline 0–30° |

上述三个分支及其已有称量权重保持原样。其训练记录的汇总见 [0.6 mm 性能对比](PERFORMANCE_COMPARISON.md)；这些指标不适用于0.3 mm Original 版本。各分支的 `RELEASE_SCOPE.md` 说明其外部运行依赖。

## English

The 0.3 mm Original release uses the November 18 checkpoint at 12,954 gradient updates. The four branches above provide AoR measurement, probe collection, perception and weighing. The three independent 0.6 mm releases above are preserved.
