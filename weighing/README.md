# Weighing agent

This package contains the target-mass task boundary and the SAC learner. It
consumes the frozen perception latent through `perception_adapter.py`.

The canonical trial configuration is `../configs/latent_observation.json`.
The runner and distributed worker require this file; catalog, perception
checkpoint, particle count, target distribution, reward, curriculum, and
checkpoint paths are not duplicated in shell arguments.

## Observation contract

The current perception-aware observation has 24 values:

```text
7 task values + 16 deterministic latent_z + history_count / 15
```

The seven task values are current mass / initial mass, target mass / initial
mass, mass removed by the previous action / initial mass, and the four previous
normalized action values. AoR and simulator particle state are excluded. The
latent is computed once from 15 endpoint records before weighing and is fixed
for the episode; missing endpoint records never silently turn into a zero latent.

`EpisodeLatentProvider` loads the endpoint JSONL, validates the requested number
of histories (10--15), and loads the frozen 16-D deployment checkpoint. It
returns one deterministic latent per catalog powder and keeps it fixed across
that weighing episode. The old posterior `mu/logvar` interface is no longer
used by the current trainer.

## Task environment

Each reset samples a target uniformly from **30%–70% of the measured initial
mass**. Success requires `abs(final-target)/target <= 0.05`; overshoot is a
terminal failure.

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

The task environment owns target mass, reward, success, overshoot and
termination. It does not import SAC. The weighing action maps to Shake 2--25
mm, speed factor 0.10--0.25, downward Incline 0--30 degrees at fixed speed
factor 0.15, and Roll 0--15 degrees. The SAC action remains four continuous
values, and the environment executes the fixed macro protocol:

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

The endpoint catalog supplies powder geometry and AoR; the simulator uses 1,300
particles for every powder. Density and numerical mass scale remain physics
parameters, while absolute mass is not a policy/reward feature.

## Learner checks and runs

A dependency-free learner smoke check uses the same 24-value schema:

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

A real Isaac run reads the complete trial from one JSON file:

```bash
bash run_visual_headful.sh
```

The launcher is `multi_gpu_parallel_worker.py`; one rank per visible GPU collects
transitions while rank 0 is the central learner. Rank 0 owns the only replay
buffer, appends transitions gathered from all ranks, performs SAC updates, and
broadcasts the updated actor, critics, entropy parameter, and gradient counter
back to the samplers.
The checkpoint includes the global replay buffer and optimizer state, so a
restart resumes the central learner rather than creating four independent
learning histories. Checkpoints include the observation/action schema and
reject old incompatible observation dimensions during load.

## Full latent training and recovery

`train_max_gpu.sh` runs the perception-aware experiment only. Its defaults
cover the endpoint-backed catalog in the 15--50 degree range, eight
environments per GPU, a 50-second weighing episode, and `learning_starts=400`.
Each rank loads eight powder rows at a time and rebuilds its Isaac environment
after every local batch, so geometry parameters such as trimer fraction remain
matched to the latent history.

The shared checkpoint is `sac_shared.pt`; it is written by rank 0 and contains
the global replay buffer, optimizer state, environment and gradient counters,
and PyTorch RNG state. The workers synchronize before loading each new powder batch, so the
AoR slots remain balanced across all ranks. `metrics_rankN.jsonl` records losses, replay size, rewards, and global
steps; `episodes_rankN.jsonl` records success, overshoot, timeout, target mass,
and retained mass.

## AoR curriculum

The default launcher uses a four-stage curriculum over the endpoint JSONL
catalog. Stage 0 samples only 30--35 degrees. At each synchronized powder
batch boundary, when the synchronized mean
relative mass error over the latest 200 completed episodes is at most 5% (and
at least 200 episodes have been observed), the next stage adds one adjacent
5-degree bin on each side. Stage 1 covers 25--40, stage 2 covers 20--45, and
stage 3 covers the full 15--50 degree range. Every
environment batch is globally balanced across the currently unlocked bins. If
the 16 global environment slots cannot be divided exactly (the three-bin
stage gives 6/5/5), the extra slot rotates between bins and the counts are
equal over the three-batch cycle. Within each bin, rows are drawn from a
deterministic shuffled permutation without replacement; once a permutation is
exhausted, a new seeded permutation is generated. This avoids catalog-order
bias while keeping restart behavior reproducible. The stage and batch cursor are written to each rank's
`progress_rankN.json` and restored on restart. Per episode,
`relative_error = abs(retained_mass - target_mass) / target_mass` is recorded
in `episodes_rankN.jsonl`; stage changes are recorded in
`metrics_rankN.jsonl` as `curriculum_update` events.

The launcher writes to the separate default run directory
`data/260010243/weighing_latent_true_action_24d_1300_incline30_aor2_25`, so it does not mix
central-learner metrics or replay with older runs. Override the JSON checkpoint
and log paths when resuming a specific central run.

---

# 中文翻译

## 称量实现

本包包含目标质量任务边界和 SAC learner，通过 `perception_adapter.py` 使用冻结的感知 latent。

唯一的试验配置是 `../configs/latent_observation.json`。运行器和分布式 worker 都读取该文件；catalog、感知 checkpoint、粒子数量、目标分布、reward、课程和 checkpoint 路径不会重复写在 shell 参数中。

## Observation 接口

当前感知增强 observation 共 24 维：

```text
7 个任务值 + 16 维确定性 latent_z + history_count / 15
```

七个任务值依次为当前质量/初始质量、目标质量/初始质量、上一次动作减少的质量/初始质量，以及上一个动作的四个归一化参数。AoR 和仿真粒子状态不进入 observation。latent 在称量前从 15 条 endpoint 记录计算一次，并在整个 episode 固定；缺失 endpoint 记录不会静默变成零 latent。

`EpisodeLatentProvider` 读取 endpoint JSONL，校验请求的历史数量（10–15），并加载冻结的 16 维部署 checkpoint。它为 catalog 中的每种粉末返回一个确定性 latent，并在该称量 episode 中保持不变。当前训练器不再使用旧的 posterior `mu/logvar` 接口。

## 任务环境

每次 reset 都从**测得的初始质量的 30%–70%**中均匀采样目标。成功条件为 `abs(final-target)/target <= 0.05`；过冲会判定为终止失败。

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

任务环境负责目标质量、reward、成功、过冲和终止，不导入 SAC。称量动作映射为 Shake 2–25 mm、速度因子 0.10–0.25、固定速度因子 0.15 的下倾角 0–30°，以及 Roll 0–15°。SAC 动作仍为四维连续值，环境执行固定宏动作流程：

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

endpoint catalog 提供粉末几何和 AoR；仿真对所有粉末使用 1,300 个粒子。密度和数值质量缩放仍然只是物理参数，绝对质量不作为策略或 reward 特征。

## Learner 检查与运行

无依赖 learner smoke check 使用相同的 24 维 schema：

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

真实 Isaac 运行从一个 JSON 文件读取完整试验配置：

```bash
bash run_visual_headful.sh
```

运行器是 `multi_gpu_parallel_worker.py`；每张可见 GPU 启动一个 rank 采集 transition，rank 0 作为中央 learner。rank 0 独占 replay buffer，汇总所有 rank 的 transition，执行 SAC 更新，再把更新后的 actor、critic、熵参数和梯度计数广播回采样端。checkpoint 包含全局 replay buffer 和优化器状态，因此重启会恢复中央 learner，而不是创建四段独立的学习历史。checkpoint 包含 observation/action schema，加载时会拒绝 observation 维度不兼容的旧 checkpoint。

## 完整 Latent 训练与恢复

`train_max_gpu.sh` 只运行感知增强称量实验。默认使用 15–50° endpoint catalog、每张 GPU 8 个环境、50 秒称量 episode 和 `learning_starts=400`。每个 rank 每次加载 8 行粉末数据，并在每个本地 batch 后重建 Isaac 环境，使三聚体比例等几何参数与 latent 历史保持一致。

共享 checkpoint 为 `sac_shared.pt`，由 rank 0 写入，包含全局 replay buffer、优化器状态、环境和梯度计数以及 PyTorch RNG 状态。worker 在加载每个新的粉末 batch 前同步，因此各 rank 的 AoR 槽位保持均衡。`metrics_rankN.jsonl` 记录 loss、replay 大小、reward 和全局步数；`episodes_rankN.jsonl` 记录成功、过冲、超时、目标质量和保留质量。

## AoR 课程学习

默认运行器使用 endpoint JSONL catalog 的四阶段课程。阶段 0 只采样 30–35°。在每个同步粉末 batch 边界，如果最近 200 个已完成 episode 的同步平均相对质量误差不超过 5%，且至少已经观测到 200 个 episode，下一阶段就在两侧各增加一个相邻的 5°区间。阶段 1 为 25–40°，阶段 2 为 20–45°，阶段 3 为完整的 15–50°范围。每个环境 batch 在当前解锁区间内全局均衡采样。如果 16 个全局环境槽位无法整除（3 个区间时为 6/5/5），额外槽位在各区间轮换，三个 batch 的总数相等。每个区间内部通过确定性的带种子无放回排列抽取数据；排列耗尽后生成新的带种子排列，从而避免 catalog 顺序偏差并保持重启可复现。阶段和 batch 游标写入每个 rank 的 `progress_rankN.json`，重启时恢复。每个 episode 的 `relative_error = abs(retained_mass - target_mass) / target_mass` 写入 `episodes_rankN.jsonl`；阶段变化以 `curriculum_update` 事件写入 `metrics_rankN.jsonl`。

运行器写入独立的默认结果目录 `data/260010243/weighing_latent_true_action_24d_1300_incline30_aor2_25`，不会将中央 learner 的指标或 replay 与旧运行混合。恢复特定中央运行时，在 JSON 中覆盖 checkpoint 和日志路径。
