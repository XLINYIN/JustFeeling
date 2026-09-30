# Weighing agent

This package contains the target-mass task boundary and the SAC learner. It
consumes the frozen perception latent through `perception_adapter.py`.

## Observation contract

The current perception-aware observation has 24 values:

```text
7 task values + 16 deterministic latent_z + history_count / 12
```

The seven task values are current mass / initial mass, target mass / initial
mass, signed mass error / initial mass, and the four previous normalized action
values. AoR and simulator particle state are excluded. `--no-perception`
selects an explicit 7-value ablation; missing endpoint records never silently
turn into a zero latent.

`EpisodeLatentProvider` loads the endpoint JSONL, validates the requested number
of histories, and loads the frozen 16-D `aor_latent_latest.pt` checkpoint. It
returns one deterministic latent per catalog powder and keeps it fixed across
that weighing episode. The old posterior `mu/logvar` interface is no longer
used by the current trainer.

## Task environment

Each reset samples a target uniformly from **400–700 mg**. When target
randomization is disabled, the default fixed target is **550 mg**.

```python
from weighing.task_environment import PowderWeighingTaskEnv, PowderWeighingTaskEnvCfg
```

The task environment owns target mass, reward, success, overshoot and
termination. It does not import SAC. The SAC action remains four continuous
values, and the environment executes the fixed macro protocol:

```text
Roll → Incline → Shake → restore → settle → task evaluation
```

The powder block size remains controlled by the endpoint catalog. The current
catalog uses 0.6 mm particles and 3,500 particles per row; the worker logs the
catalog-controlled particle mass and estimated loaded mass at startup. This is
kept fixed while comparing the 50-second timeout and randomized curriculum so
that changes in training behavior remain attributable to those two changes.

## Learner checks and runs

A dependency-free learner smoke check uses the same 24-value schema:

```bash
python weighing/train_ratio_sac.py --smoke --device cpu \
  --output /tmp/ratio_sac_perception_smoke.pt
```

A real Isaac run must provide the probe records and uses the committed
perception checkpoint by default:

```bash
$ISAACLAB_PYTHON weighing/run_isaac_ratio_sac.py \
  --probe-records data/260010243/endpoint_probes_15_50_500x7_30_deduplicated/endpoint_probes_15_50_500x7_30_deduplicated.jsonl \
  --history-count 12 --episodes 100
```

The four-GPU launcher is `multi_gpu_parallel_worker.py`; four ranks collect
transitions while rank 0 is the central learner. Rank 0 owns the only replay
buffer, appends transitions gathered from all ranks, performs SAC updates, and
broadcasts the updated actor, critics, entropy parameter, and gradient counter
back to the samplers. It accepts the same
`--probe-records`, `--perception-checkpoint`, and `--history-count` arguments.
The checkpoint includes the global replay buffer and optimizer state, so a
restart resumes the central learner rather than creating four independent
learning histories. Checkpoints include the observation/action schema and
reject old incompatible observation dimensions during load.

## Full latent training and recovery

`train_4gpu_latent.sh` runs the perception-aware experiment only. Its defaults
cover all 3,500 endpoint-backed catalog rows in the 15--50 degree range, four
environments per GPU, a 50-second weighing episode, and `learning_starts=400`.
Each rank loads four powder rows at a time and rebuilds its Isaac environment
after every local batch, so geometry parameters such as trimer fraction remain
matched to the latent history.

The shared checkpoint is `sac_shared.pt`; it is written by rank 0 and contains
the global replay buffer, optimizer state, environment and gradient counters,
and PyTorch RNG state. The workers synchronize before loading each new powder batch, so the
AoR slots remain balanced across all four GPUs. `metrics_rankN.jsonl` records losses, replay size, rewards, and global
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
`data/260010243/weighing_central_latent_4gpu_all3500_15_50_50s`, so it does not mix
central-learner metrics or replay with the earlier all-range run. Override
`RUN_ROOT` when resuming a specific central run.

For eight GPUs, use `../train_8gpu_latent.sh`. It starts eight sampler ranks,
keeps four environments per GPU, and writes to the separate
`weighing_central_latent_8gpu_all3500_15_50_50s` directory.
