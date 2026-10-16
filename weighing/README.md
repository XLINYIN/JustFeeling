# Weighing agent

This package contains the target-mass task boundary and the SAC learner. The policy receives a frozen perception latent through `perception_adapter.py`.

The only experiment configuration is `../configs/latent_observation.json`. The launcher and distributed workers read that file; catalog, perception checkpoint, particle count, target distribution, reward, curriculum, and checkpoint paths are not duplicated in shell arguments.

## Observation interface

The perception-augmented observation has 24 dimensions:

```text
7 task values + 16-dimensional deterministic latent_z + history_count / 15
```

The seven task values are current mass / initial mass, target mass / initial mass, mass removed by the previous action / initial mass, and the four normalized parameters of the previous action. AoR and simulated particle state are not included in the observation. The latent is computed once from 15 endpoint records before weighing and remains fixed for the entire episode; missing records are not silently converted to a zero latent.

`EpisodeLatentProvider` reads endpoint JSONL, validates the history count, and loads the frozen 16-dimensional `aor_latent_best.pt`. The old posterior `mu/logvar` interface is no longer used.

## Task environment

At every reset, the target is sampled uniformly between 30% and 70% of the measured initial mass. Success requires `abs(final-target)/target <= 0.05`; overshoot terminates the episode immediately as a failure.

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

The task environment owns target mass, reward, success, overshoot, and termination; it does not import SAC. SAC still emits four continuous action values, and the environment executes the fixed macro protocol:

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

The endpoint catalog supplies powder geometry and AoR. The simulator uses 1,300 particles for every powder. Density and numerical mass scaling are physics parameters only; absolute mass is not a policy or reward feature.

## Learner checks and execution

Dependency-free learner smoke test:

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

A real Isaac run reads the complete experiment configuration from one JSON file:

```bash
bash run_visual_headful.sh
```

One sampling rank is started for each visible GPU, with rank0 acting as the central learner. Rank0 owns the replay buffer, aggregates transitions from all ranks, performs SAC updates, and broadcasts actor, critic, entropy parameters, and gradient counters back to samplers. Checkpoints include the global replay buffer and optimizer state, so a restart resumes the central learner; loading validates the observation/action schema and rejects old checkpoints with incompatible dimensions.

## Full Latent training and resumption

`train_max_gpu.sh` runs only the perception-augmented weighing experiment. Defaults use the 15–50 degree endpoint catalog, eight environments per GPU, 50-second weighing episodes, and `learning_starts=400`. Each rank processes eight powders per batch and rebuilds the Isaac environment after its local batch so geometric parameters such as the trimer fraction remain consistent with the latent history.

The shared checkpoint is `sac_shared.pt`, written by rank0. It contains the global replay buffer, optimizer state, environment and gradient counters, and PyTorch RNG state. `metrics_rankN.jsonl` records losses, replay size, reward, and global steps; `episodes_rankN.jsonl` records success, overshoot, timeout, target mass, and retained mass.

## AoR curriculum

The default curriculum starts at 30–35 degrees. Once the synchronized mean relative mass error over the latest 200 completed episodes is at most 5%, and at least 200 episodes have been observed, the next stage adds a 5-degree interval on both sides: stage 1 is 25–40, stage 2 is 20–45, and stage 3 is the full 15–50 degree range. Each environment batch samples globally and uniformly from the unlocked interval, using a seeded without-replacement permutation. Stage and batch cursors are written to `progress_rankN.json` and restored on restart; episode errors go to `episodes_rankN.jsonl`, and curriculum changes go to `metrics_rankN.jsonl`.

The default output directory is `data/260010243/weighing_latent_observation_24d_1300`, kept separate from older runs. To resume a particular central run, specify its checkpoint and log paths in the JSON.

---

# 中文翻译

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
