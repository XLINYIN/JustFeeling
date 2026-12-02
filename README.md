# JustFeeling

粉末感知与称量智能体仓库。`main` 保留为分支索引；训练源码、配置和配套文件在对应版本分支中。

## 0.3 mm 小勺 · Original

2026-11-18 的 12,954 步版本。四个分支对应从粉末测量到真机称量的实际流程。

- [Plate4 安息角测量](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/aor)
- [8 mm 试探动作采集](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/probes)
- [五动作感知模型与配套权重](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/perception)
- [Hybrid SAC 称量训练、完整检查点和真机 Actor](https://github.com/XLINYIN/JustFeeling/tree/0p3mm-original/weighing)

## 0.6 mm 大勺

从安息角测量到称量训练依次使用以下四个分支。

- [Plate4 安息角测定与 20,000 组配对计划](https://github.com/XLINYIN/JustFeeling/tree/0p6mm-large/aor)
- [8 mm 六动作试探采集与粉末清单](https://github.com/XLINYIN/JustFeeling/tree/0p6mm-large/probes)
- [六动作感知智能体训练与权重](https://github.com/XLINYIN/JustFeeling/tree/0p6mm-large/perception)
- [连续 SAC 称量训练与批次 45 推理权重](https://github.com/XLINYIN/JustFeeling/tree/0p6mm-large/weighing)

## English

The 0.3 mm Original release uses the November 18 checkpoint at 12,954 gradient updates. The 0.6 mm large-spoon release provides Plate4 AoR measurement, six-action probe collection, perception training, and continuous-action SAC weighing.
