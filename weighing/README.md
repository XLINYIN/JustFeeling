# 称量智能体

本包包含目标质量任务边界和 SAC learner，通过 `perception_adapter.py` 使用冻结的感知 latent。

唯一试验配置为 `../configs/latent_observation.json`。运行器和分布式 worker 都读取该文件；catalog、感知 checkpoint、粒子数量、目标分布、reward、课程和 checkpoint 路径不会重复写在 shell 参数中。

## Observation 接口

当前感知增强 observation 共 24 维：

```text
7 个任务值 + 16 维确定性 latent_z + history_count / 15
```

七个任务值依次为当前质量/初始质量、目标质量/初始质量、上一次动作减少的质量/初始质量，以及上一个动作的四个归一化参数。AoR 和仿真粒子状态不进入 observation。latent 在称量前从 15 条 endpoint 记录计算一次，并在整个 episode 固定；缺失记录不会静默变成零 latent。

`EpisodeLatentProvider` 负责读取 endpoint JSONL、验证历史数量，并加载冻结的 16 维 `aor_latent_best.pt`。旧的 posterior `mu/logvar` 接口不再使用。

## 任务环境

每次 reset 都从测得的初始质量的 30%–70% 中均匀采样目标。成功条件为 `abs(final-target)/target <= 0.05`；过冲会立即终止并判定失败。

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

任务环境负责目标质量、reward、成功、过冲和终止；它不导入 SAC。SAC 动作仍为四维连续值，环境执行固定宏动作流程：

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

endpoint catalog 提供粉末几何和 AoR；仿真对所有粉末使用 1,300 个粒子。密度和数值质量缩放只属于物理参数，绝对质量不作为策略或 reward 特征。

## Learner 检查与运行

无依赖 learner smoke test：

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

真实 Isaac 运行从一个 JSON 文件读取完整试验配置：

```bash
bash run_visual_headful.sh
```

每张可见 GPU 启动一个采样 rank，rank0 作为中央 learner。rank0 独占 replay buffer，汇总所有 rank 的 transition，执行 SAC 更新，再把 actor、critic、熵参数和梯度计数广播回采样端。checkpoint 包含全局 replay buffer 和优化器状态，因此重启会恢复中央 learner；加载时会校验 observation/action schema，拒绝不兼容的旧维度。

## 完整 Latent 训练与恢复

`train_max_gpu.sh` 只运行感知增强称量实验。默认使用 15–50 度 endpoint catalog、每张 GPU 8 个环境、50 秒称量 episode 和 `learning_starts=400`。每个 rank 每次处理 8 个粉末，并在本地 batch 后重建 Isaac 环境，使三聚体比例等几何参数与 latent 历史保持一致。

共享 checkpoint 为 `sac_shared.pt`，由 rank0 写入，包含全局 replay buffer、优化器状态、环境和梯度计数以及 PyTorch RNG 状态。`metrics_rankN.jsonl` 记录 loss、replay 大小、reward 和全局步数；`episodes_rankN.jsonl` 记录成功、过冲、超时、目标质量和保留质量。

## AoR 课程学习

默认课程从 30–35 度开始。最近 200 个已完成 episode 的同步平均相对质量误差不超过 5%，且至少观测到 200 个 episode 后，下一阶段在两侧各增加一个 5 度区间：阶段 1 为 25–40，阶段 2 为 20–45，阶段 3 为完整 15–50 度范围。每个环境 batch 在当前解锁区间中全局均衡采样，采样顺序由带种子的无放回排列决定。阶段和 batch 游标写入 `progress_rankN.json`，重启时恢复；episode 误差写入 `episodes_rankN.jsonl`，课程变化写入 `metrics_rankN.jsonl`。

默认结果目录为 `data/260010243/weighing_latent_observation_24d_1300`，不会与旧运行混合。恢复特定中央运行时，在 JSON 中指定 checkpoint 和日志路径。
