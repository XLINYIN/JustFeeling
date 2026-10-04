# JustFeeling：Latent 称量版本

这是粉末称量项目的主版本。感知模型从 endpoint 试探历史中生成冻结的 16 维确定性 `latent_z`，称量智能体将其作为 observation 的一部分输入 SAC。AoR Observation 对照版本位于 GitHub 分支 `aor-observation-backup`。详细中文说明见 [README.zh-CN.md](README.zh-CN.md)。

## 主要接口

所有实验配置唯一来自：

```text
configs/latent_observation.json
```

称量 observation 为 24 维：7 个称量状态通道、16 维 `latent_z` 和历史数量比例。称量动作仍为四维连续动作，环境执行 `Roll → Incline → Shake → restore → settle → task evaluation`。每个粉末开始称量前使用前 15 条有效 endpoint 记录生成一次 latent，称量过程中保持不变。

粉末统一使用 1300 个仿真粒子，目标在初始质量的 30%–70% 之间连续均匀采样，目标相对误差不超过 5% 视为成功，过冲终止。课程从 `30–35°` 开始，依次扩展到 `25–40°`、`20–45°` 和 `15–50°`。三聚体作为一个刚体和一个代表性粒子计数，密度与数值质量缩放只用于物理计算。

## 已完成训练结果

完整日志和最终权重见 [`TRAINING_RESULT.md`](TRAINING_RESULT.md) 以及
`data/260010243/weighing_latent_observation_24d_1300/`。

- 四 GPU，每张 GPU 8 个环境，共 32 个环境；记录 6,517 个 episode；最终处于第 3 课程阶段。
- 最终 replay buffer 为 14,569 条 transition。
- 最近 200 个 episode：成功率 69.5%，平均误差 4.12%，中位数 3.41%。
- 最近 2,000 个 episode：成功率 67.15%，平均误差 4.93%，中位数 3.59%。

相比 AoR Observation 版本，最近 200 个 episode 的成功率高 5.0 个百分点、平均误差低 1.20 个百分点；最近 2,000 个 episode 的成功率高 10.85 个百分点、平均误差低 2.48 个百分点。这支持保留 16 维 latent。

## 启动

有头可视化：

```bash
bash run_visual_headful.sh
```

使用当前所有可见 GPU 训练：

```bash
bash train_max_gpu.sh
```
